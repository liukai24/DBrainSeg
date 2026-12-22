function varargout = kvlReadCroppedImage4D( varargin )
%
%

numberOfOutputs = 4;
if nargout > numberOfOutputs
  error( 'Too many outputs requested' )
end

output = cell( 1, numberOfOutputs );
[ output{:} ] = kvlGEMSMatlab( 'ReadCroppedImage4D', varargin{:} );

for i = 1 : nargout
  varargout{ i } = output{ i };
end
